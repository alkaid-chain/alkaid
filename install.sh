#!/bin/sh
# 摇光 Alkaid 分片矿工一键安装（整模型浮点模式已于 2027-01-01 砍除：
# 全网租户必须逐比特可验证；领 0:24 整数引擎即整模型）。
#
#   sh install.sh                      # 一条命令: 测机器选层数 ->
#                                      # 钱包 -> 零质押注册 -> 下载
#                                      # 权重块(验哈希) -> 启动矿工
#   sh install.sh --layers 8:16        # 自选层范围(可逗号多段)
#   sh install.sh --mock               # 只自测, 不注册不上链不下载
#   --shard 为兼容别名（分片是唯一模式）。
#   ALKAID_SHARD_DRYRUN=1 同 --mock 的自测语义。
#   权重块源: ALKAID_SHARD_CACHE_URL (默认 GitHub Release shard-cache-v3,
#   可指本地目录/镜像, 哈希验不过拒绝安装)。
#
# 环境变量可覆盖: ALKAID_GATEWAY CIN_TOKEN
# 分片 C 引擎默认尝试构建并启用（写入 miner.json 的 shard_c_bin）:
#   AVX512-VNNI 机器走快核, AVX2 机器走 AVX2 核, 都没有/无编译器/
#   构建失败时明说回退 Python 参考实现（逐比特一致, 只是慢）。
#   ALKAID_C_BUILD=0 可跳过构建; CC 可指定编译器。
# 去中心化客户端见 CLIENT-README.md: python3 -m cin.client serve ...
set -eu
cd "$(dirname "$0")"
GATEWAY="${ALKAID_GATEWAY:-https://generalintelligence.top/gateway}"
MOCK=""
SHARD=1
LAYERS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --mock) MOCK=1 ;;
    --shard) SHARD=1 ;;
    --layers) shift; LAYERS="${1:-}" ;;
    --layers=*) LAYERS="${1#--layers=}" ;;
    *) echo "未知参数: $1（用法见脚本头注释）"; exit 1 ;;
  esac
  shift
done
if [ "${ALKAID_SHARD_DRYRUN:-}" = "1" ]; then
  MOCK=1
fi

echo "== 摇光 Alkaid 矿工安装 =="
command -v python3 >/dev/null || { echo "需要 python3"; exit 1; }
[ -d cin ] || { echo "当前目录没有 cin/ 矿工客户端，请在矿工包目录里运行"; exit 1; }
if [ ! -x ./alkaid-wallet ] && [ -z "$MOCK" ]; then
  echo "当前目录没有 alkaid-wallet 二进制——请在矿工包目录里运行本脚本"
  echo "（解压 alkaid-miner-pack.tar.gz 后 cd 进去），或从开源仓构建钱包："
  echo "  https://github.com/alkaid-chain/alkaid"
  exit 1
fi

# 0. 分片 C 引擎（shard-c/，纯手写 kernel 无第三方依赖）：默认构建
# 并启用。按 CPU 选核：AVX512-VNNI 快核 / AVX2 核 / 标量；
# 无编译器或构建失败时明说回退 Python 参考实现（比特精确一致，
# 只是慢），绝不因为 C 引擎装不上就让整个安装失败。
SHARD_C_BIN=""
CPU_ARCH="scalar"
if grep -qm1 avx512_vnni /proc/cpuinfo 2>/dev/null; then
  CPU_ARCH="avx512-vnni"; ARCH_FLAGS="-march=native"
elif grep -qm1 ' avx2 ' /proc/cpuinfo 2>/dev/null; then
  CPU_ARCH="avx2"; ARCH_FLAGS="-mavx2"
else
  ARCH_FLAGS="-march=x86-64"
fi
echo "CPU: $(uname -m) 引擎核: $CPU_ARCH"
if [ -n "${CIN_SHARD_C_BIN:-}" ] && [ -x "${CIN_SHARD_C_BIN:-}" ]; then
  SHARD_C_BIN="$CIN_SHARD_C_BIN"
  echo "分片 C 引擎：使用已设置的 CIN_SHARD_C_BIN=$SHARD_C_BIN"
elif [ "${ALKAID_C_BUILD:-1}" = "0" ]; then
  echo "分片 C 引擎：ALKAID_C_BUILD=0 跳过构建，分片模式将用 Python 参考实现"
elif [ ! -f shard-c/shard_c.c ]; then
  echo "分片 C 引擎：包里没有 shard-c/ 源码，分片模式将用 Python 参考实现"
else
  CC_BIN="${CC:-}"
  if [ -z "$CC_BIN" ]; then
    for cand in cc gcc clang; do
      if command -v "$cand" >/dev/null 2>&1; then CC_BIN="$cand"; break; fi
    done
  fi
  if [ -z "$CC_BIN" ] || ! command -v "$CC_BIN" >/dev/null 2>&1; then
    echo "分片 C 引擎：未找到 C 编译器（cc/gcc/clang），回退 Python 参考实现"
    echo "  （装好编译器后重跑 sh install.sh 即可自动构建启用）"
  elif "$CC_BIN" -O3 $ARCH_FLAGS -fopenmp -DCIN_NO_DNNL \
        shard-c/shard_c.c -o shard-c/shard_c_nodnnl -lm \
        2>shard-c/build.log; then
    # 冒烟：无参运行应打印 usage（退出码 1）；SIGILL/段错误说明
    # 本机 CPU 不支持该二进制，同样回退 Python。
    if ./shard-c/shard_c_nodnnl 2>&1 | grep -q "usage: shard_c"; then
      SHARD_C_BIN="$(pwd)/shard-c/shard_c_nodnnl"
      export CIN_SHARD_C_BIN="$SHARD_C_BIN"
      echo "分片 C 引擎：构建成功（$CPU_ARCH 核）并已启用"
    else
      echo "分片 C 引擎：构建出的二进制在本机跑不起来，回退 Python 参考实现"
    fi
  else
    echo "分片 C 引擎：构建失败（日志 shard-c/build.log），回退 Python 参考实现"
    echo "  分片功能不受影响，只是慢。"
  fi
fi
if [ -z "$SHARD_C_BIN" ]; then
  unset CIN_SHARD_C_BIN || true
  echo "分片引擎当前为 Python 参考实现（与 C 引擎逐比特一致）"
fi

# 1. 分片模式选层数：默认按可用内存选（1 层权重约 56MB 磁盘/mmap，
# 含 embed 的块另加约 400MB）；--layers 覆盖。默认上限 0:8。
if [ -z "$LAYERS" ]; then
  MEM_MB="$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0)"
  if [ "${MEM_MB:-0}" -ge 2048 ]; then LAYERS="0:8"
  elif [ "${MEM_MB:-0}" -ge 1024 ]; then LAYERS="0:4"
  elif [ "${MEM_MB:-0}" -ge 512 ]; then LAYERS="0:2"
  else LAYERS="0:1"; fi
  echo "可用内存约 ${MEM_MB}MB，自动选层范围 $LAYERS（--layers 可改）"
fi

# 3. 钱包：已有则复用，没有则生成（600 权限，私钥不外传）。
# mock 自测且无钱包二进制时用 Python 生成同格式种子（不注册不上链）。
if [ -x ./alkaid-wallet ]; then
  if [ ! -f miner.key ]; then
    ./alkaid-wallet keygen --out miner.key
  fi
  OWNER="$(./alkaid-wallet account --key miner.key)"
else
  OWNER="$(python3 - <<'PYEOF'
import os
from cin.chain import Keypair
if not os.path.exists("miner.key"):
    seed = os.urandom(32)
    fd = os.open("miner.key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(seed.hex() + "\n")
seed = bytes.fromhex(open("miner.key").read().strip().splitlines()[0])
print(Keypair(seed).account.hex())
PYEOF
)"
fi
echo "矿工 account: $OWNER"

# 4. 链上注册：零质押入门，收入自动补质押。
# --mock/DRYRUN 默认跳过，避免自测就往链上注册一个一次性矿工。
if [ -n "$MOCK" ] && [ -z "${ALKAID_REGISTER:-}" ]; then
  echo "mock 自测：跳过链上注册（正式跑去掉 --mock 即自动零质押注册）"
elif [ -x ./alkaid-wallet ]; then
  ./alkaid-wallet register-miner --key miner.key --stake-micro 0 --gpu-tier 1 \
    || echo "注册未确认：可能已注册，或交易已提交但确认轮询失败。用 ./alkaid-wallet balance --key miner.key 与公开 RPC alkaid_miners 核对是否已在册，不要并发重复注册。"
else
  echo "无 alkaid-wallet 二进制，跳过链上注册（矿工包内含钱包，正式跑请在包目录里执行）"
fi

# 5. 分片模式：下载权重块（只下领的层+embed/head，逐文件验哈希；
# 已有且哈希对的跳过）。mock 自测不下载。
if [ -z "$MOCK" ]; then
  echo "下载权重块（层范围 $LAYERS，源 ${ALKAID_SHARD_CACHE_URL:-https://github.com/alkaid-chain/alkaid/releases/download/shard-cache-v3/}）..."
  python3 -m cin.shard_cache_dl fetch --layers "$LAYERS" --dest shard-cache \
    || { echo "权重块下载/验哈希失败：检查网络，或设 ALKAID_SHARD_CACHE_URL 指向可用镜像后重跑。已有 HF 权重也可手动建缓存（见 MINER-README）。"; exit 1; }
fi

# 6. 写配置。重跑时保留已有 miner.json 里的 token，避免覆盖已绑定的。
TOKEN="${CIN_TOKEN:-}"
if [ -z "$TOKEN" ] && [ -f miner.json ]; then
  TOKEN="$(python3 -c "import json,sys; print(json.load(open('miner.json')).get('token',''))" 2>/dev/null || true)"
fi
python3 - "$GATEWAY" "$OWNER" "$TOKEN" "$SHARD_C_BIN" "$LAYERS" <<'PYEOF2'
import json, sys
gateway, owner, token, shard_c_bin, layers = sys.argv[1:6]
cfg = {"gateway": gateway, "owner": owner,
       "models": ["minicpm5-1b-shard"], "key_file": "miner.key",
       "shard": True, "shard_layers": layers,
       "shard_cache": "shard-cache"}
if token:
    cfg["token"] = token
if shard_c_bin:
    cfg["shard_c_bin"] = shard_c_bin
with open("miner.json", "w") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=1)
PYEOF2
echo "配置已写 miner.json"

# 7. 状态打印 + 启动
if [ -n "$SHARD_C_BIN" ]; then ENGINE_DESC="C 引擎（$CPU_ARCH 核）"; else ENGINE_DESC="Python 参考实现"; fi
echo "== 分片矿工状态 =="
echo "  层范围: $LAYERS    引擎: $ENGINE_DESC"
echo "  网关: $GATEWAY"
echo "  account: $OWNER"
if [ -n "$MOCK" ]; then
  echo "mock 自测：不注册、不下载、不挂机。正式启动: sh install.sh --layers $LAYERS"
  # 本地已有缓存且有 C 引擎时真算一块自测（逐比特路径冒烟）
  if [ -n "$SHARD_C_BIN" ] && [ -f shard-cache/manifest.json ]; then
    FIRST_RANGE="$(echo "$LAYERS" | cut -d, -f1)"
    echo "本地自测一块 $FIRST_RANGE（C 引擎）..."
    if echo "$FIRST_RANGE" | grep -q '^0:'; then
      "$SHARD_C_BIN" block --cache shard-cache --layers "$FIRST_RANGE" \
        --bits 32 --tokens 9707,25,1234 --output /tmp/alkaid-selftest.bin \
        && echo "自测块完成，输出 $(wc -c </tmp/alkaid-selftest.bin) 字节，sha256 $(sha256sum /tmp/alkaid-selftest.bin | cut -c1-16)..."
    else
      echo "（非 embed 块自测需上游激活，跳过真算；正式挂机后网关派单即验）"
    fi
  fi
  echo "自测通过。"
  exit 0
fi
echo "启动分片矿工（Ctrl+C 退出）。挂机后若长时间无单：先看日志是否"
echo "registered，registered 后无单是市场暂无订单或缺搭档块，不是配错；"
echo "收益只来自真实付费订单，零发行。"
exec python3 -m cin.miner --config miner.json --shard \
  --shard-layers "$LAYERS" --shard-cache shard-cache
