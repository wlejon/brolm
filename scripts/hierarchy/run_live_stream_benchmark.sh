#!/usr/bin/env bash
# Runs the continuous 120-tick live 5-window Clockwork Stream benchmark (7 micro-models in 1 GPU process).
set -euo pipefail

BRO_HEADLESS="${BRO_HEADLESS:-/home/j/projects/bro/build-release/bro-headless}"
EVAL_JS="/home/j/projects/brolm/scripts/hierarchy/eval_live_stream.js"
OUT_JSONL="${1:-/tmp/bro_stream_eval_wave4.jsonl}"

TMP_HOST=$(mktemp -d /tmp/bro_stream_host_XXXXXX)
mkdir -p "$TMP_HOST/cfg" "$TMP_HOST/data"
cleanup() { rm -rf "$TMP_HOST"; }
trap cleanup EXIT

CFG_JSON=$(python3 -c 'import json,sys; print(json.dumps({"outJsonl": sys.argv[1]}))' "$OUT_JSONL")

BRO_STREAM_EVAL_CFG="$CFG_JSON" \
XDG_CONFIG_HOME="$TMP_HOST/cfg" \
XDG_DATA_HOME="$TMP_HOST/data" \
XDG_CACHE_HOME="${XDG_CACHE_HOME:-/home/j/.cache}" \
  "$BRO_HEADLESS" --grant files,spawn "/home/j/projects/helmapps/calculator" "$EVAL_JS"
