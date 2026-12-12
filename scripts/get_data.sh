#!/usr/bin/env bash
# Download the two public datasets into ./data (about 700 MB, mostly StockNet's raw tweets).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
[ -d data/stockemotions ]    || git clone --depth 1 https://github.com/adlnlp/StockEmotions      data/stockemotions
[ -d data/stocknet-dataset ] || git clone --depth 1 https://github.com/yumoxu/stocknet-dataset  data/stocknet-dataset
echo "data ready:"; du -sh data/*
