# 买入 ACU（卖单市场 + 可插拔支付通道）

2027-01-01。ACU 独立计价：**没有官方参考价、没有价格锚、
不承诺兑换或托底**。价格只由卖单与成交产生。

## 价格字段

- 卖单价格 `price_micro`：每 ACU 的计价单位 ×1e6
  （micro 计价单位/ACU）。计价单位由买卖双方链下约定
  （法币 / USDT / 其他），链上只托管 ACU 并记录价格事实。
- 例：卖家报 34 计价单位/ACU → `price_micro_per_acu = 34000000`；
  买 0.5 ACU 总价 = 17 计价单位（`total_quote_micro = 17000000`）。

## 公开接口

链 RPC（`http://rpc.generalintelligence.top:25748/`）：

| 方法 | 说明 |
|---|---|
| `alkaid_orders` | 订单簿（价格升序）+ `floor_price_micro_per_acu` |
| `alkaid_trades`（`limit` 可选） | 成交价历史（新→旧）+ `last_price_micro_per_acu` |

网关（同源，官网用）：

| 端点 | 说明 |
|---|---|
| `GET /gateway/market/orderbook` | 订单簿（归一化到 price_micro） |
| `GET /gateway/market/trades?limit=50` | 成交价历史 |
| `GET /gateway/market/channels` | 支付通道清单与状态 |
| `POST /gateway/market/buy-intent` | 买入意向：校验订单+返回付款说明 |

`buy-intent` 请求：`{"order_id": N, "buyer_account": "<64hex>",
"channel": "none"}`。它**不锁单、不收款、不动资金、不标记
可赎回**；先完成链下付款并人工确认者先成交。

钱包 CLI：`alkaid-wallet orders | trades | sell-order | cancel-order`
（卖单只许挂可兑来源 ACU；`--price-micro-per-acu` 自报价格）。

## 怎么买（现行，人工确认）

1. `alkaid-wallet keygen --out buyer.key`，记下 account。
2. 订单簿选单 → `POST /gateway/market/buy-intent` 拿说明。
3. 与卖家约定计价单位并链下付款；单号+买家账户+付款凭证
   发运营方人工确认。
4. 确认后验证者上链 `FillSellOrder`，托管 ACU 进入买家账户，
   成交记入 `alkaid_trades`。`alkaid-wallet balance` 查收。

## 法币 / USDT 通道（可插拔接口，未接入）

代码接口在 `cin/market.py`：`PaymentChannel` 抽象类
（`create_invoice(order, buyer_account) -> Invoice`、
`verify_payment(provider_ref) -> PaymentStatus`、`public_info()`）。
当前唯一内置实现是 `DisabledChannel`（`none`）：明确标注未接入、
不收款。`ALKAID_PAYMENT_CHANNELS` 环境变量列通道名；没有实现
的通道名一律保持 disabled 并明示，绝不假装收款。

将来接支付商时实现一个子类并注册，红线不变：

- 通道只向支付商要付款说明/查支付商侧到账，**不移动 ACU**；
- 即使支付商报 `paid`，也不自动成交——运营方确认后验证者
  才 `FillSellOrder`；
- 通道不得标记 ACU 可赎回、不得承诺价格锚或兑换；
- 支付商密钥只进运营方环境变量，不进仓库、不进文档；
- 接入前须运营方明确拍板（选商、费率、限额、退款规则）。

## 历史兼容

- 卖单交易二进制布局不变（tag 12 + i64 价格），旧区块签名/
  哈希不变、照常回放；只是字段改名 `price_micro`。
- 快照卖单同时写 `price_micro` 与旧键 `price`，读取兼容
  `price_micro` / `price` / 更旧的历史键；无 `trade_history`
  键的旧快照照常加载（历史为空）。
- 网关归一化层兼容旧节点的 milli 价格字段（×1000 转 micro）
  并丢弃旧参考价字段，滚动升级/回滚期间订单簿仍正确。
- 注意单位：旧字段是 milli（×1000）、新字段 micro（×1e6）。
  改名前生产订单簿为空、无在挂单受单位变化影响；历史成交
  若有，其原始 i64 值原样保留在链上记录中。
