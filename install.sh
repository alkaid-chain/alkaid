#!/bin/sh
# 摇光 Alkaid 矿工一键安装：检测显卡/现成引擎 -> 生成钱包 -> 零质押注册
# -> 写配置 -> 启动矿工。用法: sh install.sh [--mock]
# --mock 只自测本地全流程（不需显卡/引擎），默认跳过链上注册；
#   确要在 mock 下也注册：ALKAID_REGISTER=1 sh install.sh --mock
# 环境变量可覆盖: ALKAID_GATEWAY ALKAID_MODEL ALKAID_ENGINE CIN_TOKEN
# 分片模式（无显卡/无引擎、按层领块）不走本脚本，见 MINER-README.md
#   「分片矿工」：python3 -m cin.miner --shard --shard-layers 0:8 ...
set -eu
cd "$(dirname "$0")"
GATEWAY="${ALKAID_GATEWAY:-https://generalintelligence.top/gateway}"
MODEL="${ALKAID_MODEL:-minicpm5-1b}"
MOCK=""
[ "${1:-}" = "--mock" ] && MOCK=1

echo "== 摇光 Alkaid 矿工安装 =="
command -v python3 >/dev/null || { echo "需要 python3"; exit 1; }
if [ ! -x ./alkaid-wallet ]; then
  echo "当前目录没有 alkaid-wallet 二进制——请在矿工包目录里运行本脚本"
  echo "（解压 alkaid-miner-pack.tar.gz 后 cd 进去），或从开源仓构建钱包："
  echo "  https://github.com/alkaid-chain/alkaid"
  exit 1
fi
[ -d cin ] || { echo "当前目录没有 cin/ 矿工客户端，请在矿工包目录里运行"; exit 1; }

# 1. 显卡检测（没有也能跑 mock/核显小模型/分片模式）
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
else
  echo "未检测到 NVIDIA 显卡（核显/CPU 可跑小模型或分片模式，或用 --mock 自测）"
fi

# 2. 引擎检测：现成 Ollama / llama.cpp / vLLM / SGLang 任一即可
ENGINE="${ALKAID_ENGINE:-}"
probe() { python3 -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1]+'/v1/models',timeout=3)" "$1" 2>/dev/null; }
if [ -z "$ENGINE" ] && [ -z "$MOCK" ]; then
  for cand in "http://127.0.0.1:11434" "http://127.0.0.1:8080" \
              "http://127.0.0.1:8000" "http://127.0.0.1:30000"; do
    if probe "$cand"; then ENGINE="$cand"; echo "发现现成引擎: $ENGINE"; break; fi
  done
fi
if [ -z "$ENGINE" ] && [ -z "$MOCK" ]; then
  if command -v ollama >/dev/null; then
    echo "启动 Ollama 并拉模型（模型名需与网关派单名一致，见 README）..."
    (ollama serve >/dev/null 2>&1 &) || true
    sleep 3
    ENGINE="http://127.0.0.1:11434"
  else
    echo "未发现引擎。请任选其一安装后重跑："
    echo "  Ollama:    https://ollama.com  然后 ollama serve"
    echo "  llama.cpp: llama-server -m model.gguf --port 8080"
    echo "  vLLM/SGLang: 见 MINER-README.md"
    echo "没有显卡也可以走分片模式（按层领块、纯 CPU，见 MINER-README.md），"
    echo "或先用 sh install.sh --mock 自测全流程。"
    exit 1
  fi
fi

# 3. 钱包：已有则复用，没有则生成（600 权限，私钥不外传）
if [ ! -f miner.key ]; then
  ./alkaid-wallet keygen --out miner.key
fi
OWNER="$(./alkaid-wallet account --key miner.key)"
echo "矿工 account: $OWNER"

# 4. 链上注册：活期（spot）零质押入门，收入自动补质押；整租另需保证金。
# --mock 默认跳过，避免自测就往链上注册一个一次性矿工。
if [ -n "$MOCK" ] && [ -z "${ALKAID_REGISTER:-}" ]; then
  echo "mock 自测：跳过链上注册（正式跑去掉 --mock 即自动零质押注册）"
else
  ./alkaid-wallet register-miner --key miner.key --stake-micro 0 --gpu-tier 1 \
    || echo "注册未确认：可能已注册，或交易已提交但确认轮询失败。用 ./alkaid-wallet balance --key miner.key 与公开 RPC alkaid_miners 核对是否已在册，不要并发重复注册。"
fi

# 5. 写配置并启动（owner 签名注册，token 首次绑定）。
# 重跑时保留已有 miner.json 里的 token，避免覆盖掉已绑定的 token。
TOKEN="${CIN_TOKEN:-}"
if [ -z "$TOKEN" ] && [ -f miner.json ]; then
  TOKEN="$(python3 -c "import json,sys; print(json.load(open('miner.json')).get('token',''))" 2>/dev/null || true)"
fi
python3 - "$GATEWAY" "$OWNER" "$MODEL" "${ENGINE:-http://127.0.0.1:30000}" "$TOKEN" <<'PYEOF'
import json, sys
gateway, owner, model, engine, token = sys.argv[1:6]
cfg = {"gateway": gateway, "owner": owner, "models": [model],
       "engine": engine, "key_file": "miner.key"}
if token:
    cfg["token"] = token
with open("miner.json", "w") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=1)
PYEOF
echo "配置已写 miner.json，启动矿工（Ctrl+C 退出）..."
if [ -n "$MOCK" ]; then
  CIN_MOCK=1 exec python3 -m cin.miner --config miner.json
else
  exec python3 -m cin.miner --config miner.json
fi
