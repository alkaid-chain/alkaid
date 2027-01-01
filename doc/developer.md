# Alkaid Developer Documentation

[中文版](developer.zh-CN.md)

Testnet endpoints (verified live 2027-01-01):

- Chain RPC: `http://rpc.generalintelligence.top:25748/` (JSON-RPC 2.0 over HTTP POST; backup `http://s1.ct8.pl:25748/`)
- P2P: `node.generalintelligence.top:53330`
- Gateway: `https://generalintelligence.top/gateway`
- Site: `https://generalintelligence.top/`
- Source: https://github.com/alkaid-chain/alkaid

Units: 1 ACU = 1,000,000 micro-ACU. Amounts are written as ACU initially; the currency symbol is ∀ (∀100 = 100 ACU). Zero issuance: no faucet, no block reward. Miner income only from real paid orders; settlement splits 85% miner / 15% protocol fee (half burned). Only real-order-earned or validator-marked bought ACU is `redeemable`; genesis/test ACU is non-redeemable and cannot be laundered into redeemable.

## 1. Chain RPC API

POST JSON-RPC 2.0. Errors: `{"error":{"code":-32000,"message":"..."}}`.
Rate limits apply per-IP and globally; HTTP 429 means slow down.

| Method | Params | Returns |
|---|---|---|
| `alkaid_height` | — | `{height}` |
| `alkaid_stats` | — | `{height, models, miners, total_issued_micro, total_workload_micro, settled_tasks, open_orders, recent_settlements[], unit}` |
| `alkaid_balance` | `{account: 64-hex}` | `{balance, redeemable, non_redeemable, stake, unit}` (micro-ACU) |
| `alkaid_nonce` | `{account}` | `{nonce}` |
| `alkaid_block` | `{height}` | `{height, hash, parent_hash, validator, tx_count, block_hex}`; error `block not found` if pruned/absent |
| `alkaid_models` | — | `{models:[{model_id, version, total_params, moe_active_permille, attn_flops_per_token, precision_tier, weights_hash}]}` |
| `alkaid_miners` | — | `{miners:[{account, gpu_tier, stake}]}` |
| `alkaid_orders` | — | sell-order book cheapest first `{orders:[{order_id,seller,amount_micro,price_micro_per_acu,total_quote_micro}], floor_price_micro_per_acu, quote}` |
| `alkaid_trades` | `{limit?}` (default 50, max 1000) | `{trades:[{order_id,seller,buyer,amount_micro,price_micro_per_acu,height}], last_price_micro_per_acu, quote}` |
| `alkaid_bond` | `{contract_id}` | `{found, miner, beneficiary, amount_micro, redeemable_micro, expiry_height}` |
| `alkaid_finality` | — | `{height, finalized_height, finalized_hash, validators, quorum}` |
| `alkaid_checkpoint` | `{height?}` (default finalized) | `{found, height, hash, signers[], checkpoint_hex}` |
| `alkaid_evidence` | — | `{double_sign:[], vote_equivocation:[]}` slashing evidence |
| `alkaid_submitTx` | `{tx_hex}` | `{accepted:true, mempool}`; signed tx, signature v2 (chain-id 25748, genesis domain, expiry height) |
| `alkaid_faucet` | — | always error: faucet permanently disabled |
| `alkaid_produceBlock` | — | disabled on public node (timer-driven) |

Price note: `price_micro_per_acu` is micro quote-units per ACU; the quote unit is agreed off-chain between buyer and seller. There is no official anchor price; prices come from trades only.

Examples (verified against the public endpoint):

```bash
curl -s -X POST http://rpc.generalintelligence.top:25748/ \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"alkaid_height","params":{}}'
# {"id":1,"jsonrpc":"2.0","result":{"height":405736}}

curl -s -X POST http://rpc.generalintelligence.top:25748/ \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"alkaid_stats","params":{}}'
# {"result":{"height":405737,"miners":6,"models":24,"open_orders":0,
#  "settled_tasks":17,"total_issued_micro":10000000000000, ...}}

curl -s -X POST http://rpc.generalintelligence.top:25748/ \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"alkaid_balance","params":{"account":"<64-hex account>"}}'
# {"result":{"balance":33982,"non_redeemable":33982,"redeemable":0,"stake":50000,"unit":"micro-ACU"}}
```

## 2. Gateway API

Base: `https://generalintelligence.top/gateway`. Paid chat requires an API key (`X-Api-Key`); admin endpoints require `X-Admin-Token` (fail-closed).

| Endpoint | Method | Description |
|---|---|---|
| `/stats` | GET | gateway stats: miners online, tasks done, shard jobs, audit mode |
| `/chain-stats` | GET | proxied `alkaid_stats` |
| `/chain-orders` | GET | proxied order book |
| `/market/orderbook` | GET | `{orders, floor_price_micro_per_acu, quote}` |
| `/market/trades` | GET | filled-trade history |
| `/market/channels` | GET | buy channels (pluggable fiat/USDT interface; unconnected channels are labelled, no fake payment) |
| `/market/buy-intent` | POST | register buy intent against a sell order |
| `/v1/chat/completions` | POST | OpenAI-compatible chat (API key required; auto escrow+settle on chain) |
| `/lease/offers` | GET | reserved-lease offers + parameters (spot discount, SLA curve, probe settings) |
| `/lease/offer` `/lease/accept` `/lease/calibrate` `/lease/probe/run` `/lease/stable-pool` `/lease/settle` | POST | lease lifecycle (admin) |
| `/miner/register` `/miner/poll` `/miner/complete` `/miner/partial` `/miner/abandon` | POST/GET | whole-model miner protocol (see §4) |
| `/shard/spec` | GET | integer shard spec: model, version, spec hash, layers, block format |
| `/shard/register` `/shard/poll` `/shard/complete` `/shard/reject` `/shard/submit` `/shard/job` | POST/GET | shard miner protocol (see §4) |

Reference gateway prices (micro-ACU per 1M tokens in+out combined, min 2,000 micro/order; reference quote only, miners may set their own): minicpm4-0.5b 8,000; minicpm5-1b 15,000; minicpm5-2b 30,000; minicpm4-8b 80,000; qwen4-35b-a3b 60,000. Miner keeps 85%.

```bash
curl -s https://generalintelligence.top/gateway/chain-stats
curl -s https://generalintelligence.top/gateway/market/orderbook
curl -s https://generalintelligence.top/gateway/shard/spec
curl -s https://generalintelligence.top/gateway/lease/offers
```

## 3. Wallet CLI

Build: `cargo build --release` in `alkaid-chain/` → `alkaid-wallet`. Key file: one line, 64 hex chars = ed25519 seed. `--seed-label` derives a public dev key (testnet only, never for value).

```bash
alkaid-wallet keygen --out miner.key
alkaid-wallet account --key miner.key
alkaid-wallet balance --key miner.key        # balance / redeemable / stake
alkaid-wallet nonce --key miner.key
alkaid-wallet transfer --key miner.key --to <account> --amount-micro <n>
alkaid-wallet register-miner --key miner.key --stake-micro 50000 --gpu-tier 1
alkaid-wallet escrow --key buyer.key --task-id <id> --amount-micro <n> --deadline-blocks 600
alkaid-wallet settle --key buyer.key --task-id <id> --miner <account> ...
alkaid-wallet lock-bond --key miner.key --beneficiary <account> --expiry-blocks <n> ...
alkaid-wallet release-bond --key miner.key ...
alkaid-wallet orders                          # sell-order book
alkaid-wallet trades                          # filled trades
alkaid-wallet sell-order --key miner.key ...  # redeemable ACU only
alkaid-wallet cancel-order --key miner.key ...
```

The wallet signs locally, submits via `alkaid_submitTx`, and waits for the signer's nonce to advance (block inclusion proof) before reporting success. Escrow amount must strictly equal settle payment. Escrow refund before `deadline_height` is rejected (`EscrowLocked`).

## 4. Miner protocol

Quick start: download the miner pack from the site, run `./install.sh` (detects GPU and existing Ollama/llama.cpp/vLLM/SGLang engines, builds the C shard engine by default, falls back to Python with a clear message if no compiler), or run manually:

```bash
python3 -m cin.miner --gateway https://generalintelligence.top/gateway \
  --owner <account-hex> --models minicpm5-1b --engine http://127.0.0.1:30000
# shard mode (any hardware, CPU/dev board OK):
python3 -m cin.miner --shard --shard-layers 0:8 ...
```

Registration: owner account (64-hex) must ed25519-sign the registration (300s window); token TOFU only after signature. Spot miners may register with zero stake; income auto-tops stake. Miners dial out — no public IP/port needed, NAT OK.

Whole-model mode: the miner client speaks OpenAI-compatible `/v1/chat/completions` + `/v1/models` to any local engine. Model identity is checked by canary question bank + fingerprint (effort proof, not identity proof — honest boundary).

Shard mode (bit-exact): the model is cut into layer blocks under an integer spec (int32 fixed-point activations 2^16, int16 weights with power-of-two scales, integer LUT nonlinearities; interface quant bits 32/12/8). Integer addition is associative, so any hardware/parallel order produces bit-identical output. Hash chain per block:

```
H_i = sha256(H_{i-1} | block_index | sha256(input) | output)
```

Verification = spot-recompute one block and compare hash; 1-bit deviation is always detected. Audit is asynchronous: results are delivered optimistically, audit runs in parallel, each hop verifies the hash chain in transit; detected cheating slashes the bond and marks the result invalid. Default audit parameters: spot-check p=0.1 × slash m=20 (cheating EV negative). Block size is miner-chosen; layer 0 embeds, last layer returns the head. Pay splits by layers×steps via escrow/settle.

Shard frame fields (via `/shard/register|poll|complete|submit|job`): miner id, owner, layer ranges `[a,b)`, embed/head flags, job id, step, block index, input hash, output (base64), chain hash. Submitter identity must equal the assigned miner; audit reports verify reporter identity.

## 5. Client SDK (decentralized client)

`cin/client.py`: embedded light node, discovers shard holders, assembles the pipeline locally, verifies hash chain, escrows/settles on chain, exposes an OpenAI-compatible API on 127.0.0.1. No central gateway required.

```bash
python3 -m cin.client serve --host 127.0.0.1 --port 8791
python3 -m cin.client discover
python3 -m cin.client generate --tokens <ids> --max-tokens 8
python3 -m cin.client refund --key-file buyer.key --task-id <id>
curl -s http://127.0.0.1:8791/v1/models
curl -s http://127.0.0.1:8791/v1/chat/completions -d '{"model":"minicpm5-1b","messages":[...]}'
```

Options: `--peer`, `--bootstrap`, `--rpc`, `--key-file`, `--bits {32,12,8}`, `--audit-rate`, `--pay-micro`, `--escrow-deadline-blocks`.

## 6. Model registration and slicing

Models are registered on chain as `(model_id, version)` with `total_params`, `moe_active_permille`, `precision_tier`, and `weights_hash`. Slicing is a deterministic algorithm: the same open weights slice bit-identically whoever does it; the spec hash on chain settles trust. Open weights anyone can register; closed models cannot enter (weights must be public to slice and verify). A new version = new spec hash; orders pin the version. Example: model 19 version 3 = integer shard spec, weights_hash `4bfccffa…f325db`, precision_tier 3. Query the registry with `alkaid_models`; query the live shard spec with `GET /gateway/shard/spec`.

Weight distribution is P2P: blocks are content-addressed; miners fetch only their block from other holders (verify per chunk), fall back to the origin and slice locally, then become a source.

## 7. Reserved lease / spot

Reserved （整租）: miner-set offer (model, concurrent capacity units, window, rent micro-ACU/hour, bond locked on chain). Platform buys whole units only, capped by buyer-purchased stable pool; no buyer → no lease. SLA ≥99% full rent; 95–99% deduct 5% rent per missing 1%; 90–95% settle at spot; <90% or cheating: no rent, slash 50% bond, demote to spot. Anti-Sybil: rent is verified concurrent capacity, not wallets — random simultaneous full-concurrency probes to all contracts.

Spot （随时）: default tier, come-and-go, suggested 0.6× reserved effective price, no SLA/bond, fills residual demand; scheduling priority to reserved.

Live parameters: `GET /gateway/lease/offers`.

## 8. Error codes

| Error | Meaning |
|---|---|
| RPC `-32000` + message | generic RPC error; read the message |
| `unknown method` | method not in table above |
| `account required` / bad account hex | account must be 64 hex chars |
| `height required` / `block not found` | missing height / pruned or absent block |
| `tx_hex required` / `bad tx encoding` | malformed signed tx |
| `faucet disabled: ...` | no free ACU, by design |
| `produceBlock disabled on public node` | timer-driven production |
| `EscrowLocked` | refund attempted before escrow deadline |
| HTTP 401 | missing/invalid API key or admin token (fail-closed) |
| HTTP 429 | rate limited; back off |

## 9. Performance (measured, with conditions)

- C shard engine: single-sequence decode 113 ms/token, batch-64 throughput 20.44 tok/s (EPYC, ~1.5-core quota, MiniCPM5-1B integer spec, bit-exact). Python reference is ~250× slower wall-clock.
- Async audit delivery: 3.77s → 1.86s (2.03×) on the measured shard job; audit cost moved off the delivery path.
- Integer spec accuracy: logits error 0.085% vs float original, top1 32/32 (1B). Interface int8 top1 87.5%, int12 93.75%, exact int32 100%.
- Chain: ~1 block/second; BFT 4 validators, quorum 3 (same operator currently — process-level fault tolerance, not independent-operator BFT yet).

These are testnet measurements under stated conditions, not guarantees.
