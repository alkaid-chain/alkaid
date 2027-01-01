# Alkaid

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Русский](README.ru.md)

Alkaid （摇光， the seventh star of the Big Dipper) is an independent L1
inference network: miners do inference work, get paid for the work, and are
slashed for cheating. Models are mathematically split into shards; any
hardware can claim a shard and compute. An integer spec fixes the arithmetic,
so verification is as simple as a hash — spot-recompute a shard, compare
hashes, and a single flipped bit is always caught.

## What is Alkaid?

- **Compute itself is the value.** Inference has real buyers, electricity is
  a real cost, idle devices are a real surplus. The chain only does
  accounting and verification.
- **Prices come from trades.** The platform does not set prices. Miners quote
  by their costs, buyers bid by their budgets, and the clearing price forms
  in the market. The platform only matches, escrows, settles, and publishes
  trade prices.
- **Zero issuance.** No block rewards, no faucet. Miner income comes only
  from real paid orders; genesis/system ACU is non-redeemable and cannot be
  laundered into redeemable ACU. ACU is Alkaid's own unit of account
  (1 ACU = 1e18 reference FLOPs), anchored to no external currency. The
  amount symbol is **∀** (∀100 = 100 ACU); amounts are written in ACU for
  now and will switch over gradually. Code and APIs use ACU / micro-ACU.
- **Shards, any hardware.** Professional accelerators, GPUs/NPUs, old
  graphics cards, CPUs, dev boards, routers, watches — each claims shards
  in proportion to its compute and earns accordingly. There is no
  whole-model threshold. MoE experts are natural shard boundaries, so
  giant models (DeepSeek/GLM/Kimi class) can be assembled by the swarm.
- **Integer spec, bit-exact.** Activations are int32 fixed-point, weights
  int16, nonlinearities are lookup tables. Integer addition is associative,
  so any parallel order gives bit-identical output; kernels with no
  floating point inside can use state-of-the-art integer kernels and stay
  verifiable. Verification is spot-recomputation against a hash — no
  tolerance, no scoring.
- **Latency and stability are bought with redundancy.** Shards are raced
  across replicas, scheduled for locality, and failed over automatically;
  a higher bid buys wider replication, so SLA is continuously adjustable.
  At the same price, a swarm with no single point of failure is steadier
  than a single-point service. MTP multi-token prediction heads provide
  speculative decoding to cut single-stream depth.
- **Weights are distributed peer-to-peer.** Shard weights are
  content-addressed; miners download a shard from neighbours holding it and
  verify the hash. If the swarm has no copy, they fetch the original
  weights, shard locally, and become a new source.
- **Fully decentralized.** The client carries a node and exposes an
  OpenAI-compatible API on local `127.0.0.1`; applications connect to
  localhost. Domains and gateways are not architectural requirements.
  Buyers, miners, and validators are roles of the same software.
- **Spec fixed, implementation open.** The chain fixes only the integer
  spec, verification, and settlement rules. Language, kernels, hardware,
  and optimization compete freely — the Bitcoin path.

One miner form: integer matrix blocks. Subnets register paid task
templates (inference / training / rendering / scientific compute);
buyers supply the instance data, miners run uniform verified blocks.
Zero-stake spot start, income auto-tops stake. See `doc/SUBNET.md`.
(The whole-model / lease route was removed 2027-01-01.)

## Status (honest labeling)

Testnet running (launched 2026-12-27). Done: chain and wallet, gateway
auto-escrow settlement, on-chain bond locking/slashing, shard miners with gateway pipeline
assembly, end-to-end cheat detection and slashing, red-team audit and fixes
(`doc/REDTEAM.md`), formal proofs of chain rules and gateway (`formal/`,
in progress).

Not done: single validator (multi-validator BFT not yet), first real
external miner and buyer, ACU purchase on-ramp undecided, model-identity
proof for whole-model mode (shard mode already solves it bit-exactly),
shard KV cache and the fast C engine (`shard-c/`, in progress),
decentralized client packaging. Closed-source models cannot join — without
public weights there is nothing to shard and verify.

## Building

```sh
# Chain and wallet (Rust)
cd alkaid-chain && cargo build --release && cargo test

# Gateway / miner (Python 3, standard library + numpy)
python3 -m cin.miner --help        # miner (including --shard mode)
./install.sh                        # one-click miner install
```

Miner details: `doc/MINER-README.md`. Design documents: `doc/`. Integer
shard spec and experiment report: `doc/shard-spec/`.

## License

Alkaid is released under the terms of the MIT license. See `LICENSE` for
more information.

## Development Process

The `main` branch is regularly built and tested, but it is not guaranteed
to be completely stable. The contribution workflow is described in
`CONTRIBUTING.md`.

## Testing

Testing and code review are the bottleneck for development. Developers are
strongly encouraged to write unit tests for new code. Run the full suite
with:

```sh
./test.sh
```

Changes should be tested by somebody other than the developer who wrote
the code. This is especially important for large or high-risk changes.

## Translations

README translations live beside this file (`README.zh-CN.md`,
`README.ja.md`, `README.ko.md`, `README.es.md`, `README.ru.md`). The
English version is canonical; translations should track it. Translation
fixes are welcome as pull requests.
