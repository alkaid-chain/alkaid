#!/bin/sh
set -e
cd "$(dirname "$0")"
echo "== Rust chain =="
(cd alkaid-chain && cargo test --release)
echo "== Python gateway/miner =="
python3 -m pytest tests/ -q || python3 -m unittest discover -s tests -v
echo "all tests passed"
