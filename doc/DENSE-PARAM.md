# Dense parameterization: one template, any dense model

2027-01-01. HEXUXIU order: dense first, multi-model listing; MoE
(DeepSeek, lezi's ask) deferred. Local only, not deployed, no chain
state changed.

## What was hardcoded (inventory)

`cin/shard.py` assumed MiniCPM5-1B everywhere:

| Site | Hardcoded | Now |
|---|---|---|
| module constants | H=1536 INTER=4608 LAYERS=24 NQ=16 NKV=2 HD=128 | `ModelConfig`, defaults = MiniCPM5-1B |
| RoPE tables | theta=5e6, HD=128 | per-config tables, cached |
| rmsnorm | eps=1e-6, divide by H | `cfg.norm_eps`, `cfg.hidden` |
| attention scale | 46341/2^19 (=1/sqrt(128)) | `round(2^19/sqrt(head_dim))`, HD=128 → 46341 |
| block_forward | NQ/NKV/HD/GROUP globals | `sw.cfg` |
| iface codec | H, EXACT_DIMS (MiniCPM outlier dims) | `cfg.hidden`, `cfg.exact_dims` (empty for new models) |
| ALC1 compression | H, exact section = T*32 | cfg-driven section sizes |
| build_cache | `model.layers…` names, separate lm_head, bf16 only | prefix resolution (`model.`/`model.model.`/bare), tied embeddings, BF16/F16/F32 tensors |
| spec_hash | FA+FW+LUTs only | non-default config committed in payload; **default payload byte-identical** |
| reference_generate / spec_announcement | LAYERS, "of 24" | `cfg.layers` |

Still hardcoded outside this change (wiring, deploy-pending):
`cin/shard_gateway.py`, `cin/miner.py`, `cin/client.py` use
`S.LAYERS` for pipeline tiling/head detection; C engine
(`shard-c/`) is MiniCPM-shaped. Gateway/miner multi-model dispatch
is the next wiring step, not done here.

## ModelConfig

`cin.shard.ModelConfig.from_hf_config(config.json)` reads
layers/hidden/intermediate/heads/kv_heads/head_dim/vocab/
rope_theta/rms_norm_eps/tie_word_embeddings. Manifest stores the
config; `ShardWeights.cfg` drives inference. Spec hash for a
non-default model commits the full config + its RoPE tables.

Supported: dense decoder-only, RMSNorm, RoPE (rotate-half),
GQA/MQA/MHA, SwiGLU, tied or untied head, BF16/F16/F32 weights
(embedding cache file still assumes BF16 source for the v3-style
embed path).

Rejected loudly at config load (not approximated): MoE
(num_experts/moe_intermediate_size), MLA (kv/q_lora_rank),
attention/MLP bias, non-SiLU activation, rope_scaling,
rope_interleaved. Also unsupported: qk-norm (Qwen3-style — no
config flag, would fail on unexpected tensors), multimodal
encoders, SSM/Mamba, sliding-window attention.

## Regression: MiniCPM5-1B unchanged

- `spec_hash(manifest fw)` recomputed =
  `4bfccffacf7ad56fbc544742dba1e2d1bd3a5339eb19cfeb09af916b14f325db`
  — identical to chain model 19 v3. Parameterization did not move
  the registered spec.
- `tests/test_shard.py` OK (Paris tokens, single vs 3-block).
- `tests/test_subnet.py` 9/9 incl. new dense multi-model case.

## Second model proof: SmolLM2-135M

Chosen because every dimension differs from MiniCPM5-1B: 30 layers,
hidden 576, intermediate 1536, 9 heads / 3 KV heads, head_dim 64,
vocab 49152, rope_theta 1e5, eps 1e-5, tied embeddings, Llama arch.
Weights (269 MB safetensors) + cache in `dense-staging/`
(not in repo; script `dense-staging/run_second.py`).

- Integer cache: 325.7 MB int16 (272 FW entries), built in 7.1 s.
  spec_hash `a491ff2889b0d3a99a4a86fbc502b952ed0ba78818bdf8bf387ee8dc4eaf20ed`.
- 3-block shard generation (0:10/10:20/20:30) == single block,
  bit-exact tokens, hash chain heads recorded per prompt.
- Top-1 agreement vs fp32 reference (teacher-forced along fp
  greedy path, 4 prompts x 8 steps): **32/32 = 1.000**.
- Sample: "The largest planet in our solar system is" ->
  " Jupiter. It is the largest"; "def fibonacci(n):" -> "\n    if n == 0".
- Speed: 1.6–3.5 s/token Python reference on this VM (full
  re-forward per token, no KV cache; C engine is MiniCPM-only
  for now). Fidelity number is the point, not speed.

## Subnet template

`cin/subnet.py` inference splitter accepts
`params={"config": <HF config.json dict>, "name": ..., "block_layers": n}`:
splitter derives layers/hidden from config, commits config into
every block's params (hence input_hash/manifest), rejects MoE
configs with SubnetError. Legacy layers/hidden params unchanged.

## Listing a new dense model (steps)

1. Get HF `config.json` + safetensors; `ModelConfig.from_hf_config`
   must accept it (else it's MoE/MLA/etc. — stop).
2. `build_cache(safetensors, cache_dir, cfg=cfg)` → manifest +
   spec_hash. Anyone rebuilding gets the identical spec_hash
   (deterministic quantization) — that hash is the listing identity.
3. Verify: 3-block vs 1-block generation bit-exact; top-1 vs fp
   reference on a few prompts.
4. Instantiate subnet inference template with the config +
   spec_hash as buyer data; miners fetch block weight files by
   hash (distribution wiring pending).
5. On-chain registration of the new spec_hash = separate,
   HEXUXIU-approved step (not done here).

## Not done

MoE/MLA/multimodal/SSM templates; qk-norm; gateway/miner/client
multi-model dispatch; C engine parameterization; weight-block
distribution for new models; exact_dims selection for new models
(codec bits 8/12 works with none, less byte-optimal); on-chain
registration of SmolLM2 spec.
