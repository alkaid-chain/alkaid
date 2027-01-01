#!/bin/sh
# Rebuild alkaid-miner-pack/ + alkaid-miner-pack.tar.gz from source.
# Contents: cin/ (miner + gateway + decentralized client), shard-c/
# C engine source (no third_party, no prebuilt binaries -- install.sh
# builds it on the miner's machine and falls back to Python),
# alkaid-wallet binary, install.sh, docs, example configs.
# Wallet binary source: alkaid-chain/target/release/alkaid-wallet if
# present, else the wallet already in the previous pack.
set -eu
cd "$(dirname "$0")"
PACK=alkaid-miner-pack
WALLET_SRC=""
if [ -x alkaid-chain/target/release/alkaid-wallet ]; then
  WALLET_SRC=alkaid-chain/target/release/alkaid-wallet
elif [ -x "$PACK/alkaid-wallet" ]; then
  WALLET_SRC="$PACK/alkaid-wallet"
else
  echo "no alkaid-wallet binary found (build alkaid-chain first)" >&2
  exit 1
fi
TMP_WALLET="$(mktemp)"
cp "$WALLET_SRC" "$TMP_WALLET"
rm -rf "$PACK"
mkdir -p "$PACK/cin" "$PACK/shard-c"
cp cin/*.py "$PACK/cin/"
cp shard-c/shard_c.c shard-c/luts.h shard-c/Makefile \
   shard-c/README.md shard-c/gen_luts.py "$PACK/shard-c/"
cp install.sh MINER-README.md CLIENT-README.md LEASE.md PRICING.md \
   miner.example.json client.example.json "$PACK/"
# BUILD-WALLET.md lives only in the pack historically; keep it if present in git-less tree
[ -f BUILD-WALLET.md ] && cp BUILD-WALLET.md "$PACK/" || true
cp "$TMP_WALLET" "$PACK/alkaid-wallet"
chmod +x "$PACK/alkaid-wallet" "$PACK/install.sh"
rm -f "$TMP_WALLET"
# no caches, keys, configs or build artifacts in the pack
find "$PACK" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$PACK" \( -name "*.key" -o -name "miner.json" -o -name "*.log" \
  -o -name "shard_c_nodnnl" -o -name "*.bak-*" \) -delete
tar czf alkaid-miner-pack.tar.gz "$PACK"
sha256sum alkaid-miner-pack.tar.gz
ls -la alkaid-miner-pack.tar.gz
tar tzf alkaid-miner-pack.tar.gz | sort
