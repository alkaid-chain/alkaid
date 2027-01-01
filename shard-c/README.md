# shard-c — 摇光分片整数推理 C 引擎

比特精确实现 `cin/shard.py` 整数规范（激活 int32 定点 2^16、LUT 非线性、
对称舍入、整数 rmsnorm/softmax、attention 46341>>19）。权重两档，由缓存
manifest 的 `weight_bits` 决定，引擎自动识别：int16 每矩阵幂标度 FW
（v3 已注册），或 int8 每输出行幂标度 FW + per-row int8 embedding
（新档，激活不变，见 `../underlayer/impl-1-3.md`）。同输入与 Python
参考逐比特一致，验证 = 重算 + SHA256 对比，无容差。

## 构建

```sh
make shard_c          # 含 oneDNN 后端 + brotli（--comp 帧）；需 libbrotli-dev
make shard_c_nodnnl   # 纯手写 kernel，无第三方依赖（矿工包友好；--comp 明确报错）
make bench_kernels    # kernel 选型实测
```

oneDNN 预编译包获取（v3.15 omp linux x64）：
`https://github.com/uxlfoundation/oneDNN/releases/download/v3.15/onednn-v3.15-omp-linux-x64.tar.gz`
解压到 `third_party/onednn/`。llama.cpp / XNNPACK 源码在
`third_party/`（仅选型对照与 llama-bench 对比，不链接进引擎）。

## 用法

```sh
# 分片 block（矿工）：层范围 a:b，token 列表或 residual 二进制输入
./shard_c block --cache ../shard-cache --layers 0:8 \
    --tokens 9707,25,1234 --bits 32 --output out.bin
./shard_c block --cache ../shard-cache --layers 8:16 \
    --input out.bin --T 3 --bits 32 --output out2.bin
./shard_c block --cache ../shard-cache --layers 16:24 \
    --input out2.bin --T 3 --bits 32 --head
# -> {"next_token": N, "logits_hash": "..."}（全位置 logits int64 LE 的 SHA256）

# int8 档缓存同用法（manifest 自动识别）；--comp = ALC1 字节分道
# 无损压缩帧进出（与 cin/shard.py iface_encode_comp 逐字节一致）
./shard_c block --cache ../shard-cache-int8 --layers 0:8 \
    --tokens 9707,25,1234 --bits 32 --comp --output out.alc
./shard_c block --cache ../shard-cache-int8 --layers 8:16 \
    --input out.alc --T 3 --bits 32 --comp --output out2.alc

# 生成：分页 KV cache + 连续批处理调度
./shard_c gen --cache ../shard-cache --tokens 9707,25,1234 --n 16
./shard_c gen --cache ../shard-cache --tokens 9707,25,1234 --n 16 --batch 32
./shard_c gen --cache ../shard-cache \
    --prompts "1,2,3;4,5,6,7" --ns 8,4 --max-batch 2
./shard_c gen --cache ../shard-cache --tokens 9707,25,1234 --n 16 --no-kv
# 输出每行: seq step token last_position_logits_sha256；计时 JSON 在 stderr
```

环境变量：`CIN_INT8_KERNEL=busd|widen`（int8 hand kernel：默认
vpdpbusd 原生路径，widen 为 sign-extend 到 vpdpwssd 的 A/B 对照）、
`CIN_KERNEL=auto|hand|dnnl|scalar`（默认 auto：行数 ≥
`CIN_DNNL_MIN_ROWS`（默认 8）走 oneDNN，否则手写 vpdpwssd）、
`CIN_THREADS` / `--threads`（默认 2）、`CIN_PLANE_DIR`（oneDNN 权重
字节平面派生文件目录，默认 `<cache>/planes`，首次使用自动生成后 mmap）。

## 矿工接入

`cin/miner.py` 的 `ShardMinerClient.compute_block`（网关轮询与
直连服务共用）：矿工包 `install.sh` 默认构建 `shard_c_nodnnl`
并自动设置 `CIN_SHARD_C_BIN` + 写 `miner.json` 的 `shard_c_bin`，
分片矿工默认走 C 子进程；无编译器/构建失败/CPU 不支持
AVX512-VNNI 时 install 明说回退 Python 参考路径。手动指定
`CIN_SHARD_C_BIN=/path/to/shard_c` 或 `--shard-c-bin` 亦可。
运行时 C 失败时回退 Python 并打日志；`CIN_SHARD_C_STRICT=1`
时不回退、直接报错。

## 设计要点

- **矩阵乘选型**（详见 BENCH.md）：硬标准 = 内部无浮点、整数累加。
  ggml Q8_0（fp16 块缩放 + float 累加）与 XNNPACK qs8（float
  requantization_scale、输出 int8 截断）不合格；KleidiAI 仅 Arm。
  oneDNN s8/u8×s8→s32（无 scale/zero-point）以 8 字节平面分解精确
  实现规范矩阵乘，batch ≥8 时比手写快 2.5–4×；decode/block 的
  GEMV 形状 oneDNN 慢约 4×（8 平面 primitive 开销），故该形状用
  手写 AVX512-VNNI vpdpwssd（11-bit 分块，溢出界证明在源码注释）。
  两者纯整数、加法结合律保证任意并行顺序比特精确。
- **KV cache**：PagedAttention 式分页块表（块 = 16 位置 × 全部层
  K/V int32），引用计数共享 + append 时 copy-on-write（同 prompt
  batch 只 prefill 一次再 fork）。
- **调度**：连续批处理（iteration-level）：槽位空出即准入新序列
  prefill，decode 每步批量推进全部活跃序列，完成即退役释放块。
  未做 chunked prefill（prefill 与 decode 不混批）。
- 权重 mmap（.npy 缓存原样），分片矿工只页入自己层范围。

## 验证

```sh
python3 test_align.py        # C vs Python 参考：token/哈希链/batch/三后端
python3 test_miner_c.py 2    # 3 矿工分片端到端 vs reference_generate
python3 bench.py all         # kernel/gen/llama.cpp 基准 -> bench_results.json
```
